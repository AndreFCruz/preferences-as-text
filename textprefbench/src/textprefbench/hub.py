"""Where the benchmark lives on the Hugging Face Hub, its download, and the check of files against MANIFEST.json.

A download is a folder holding MANIFEST.json ({"files": {path: {bytes, sha256, …}}}) and the files of some parts.
Every file is checked against MANIFEST.json before it is read: its size each time, its SHA-256 once per process.
Nothing is ever imported or run from a download.
"""
from __future__ import annotations

import fnmatch
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TypeVar

from textprefbench import datasets, fileio
from textprefbench.errors import (
    NOT_WRITABLE,
    NO_SPACE,
    InputError,
    IntegrityError,
    RunStopped,
    say,
    unwritable,
    warn,
)

REPO_ID = "acruz/TextPrefBench"
TESTED_REVISION = "c7834caeed7829b1aca2813b76ed84260c4294b0"  # bumped per release with known_manifests.json
PARTS = {"core": ["MANIFEST.json", "reference_results.json", "matched_results.json", "data/core/**",
                  "linking/keys/*/user_order_*.npy"],
         "baselines": ["weights/**", "predictions/**"],
         "linking": ["linking/**"]}
SOURCE = ".textprefbench/source.json"  # what `download(local_dir=…)` fetched: repo, revision, parts, version
CACHE_FOLDER = "datasets--" + REPO_ID.replace("/", "--")  # the repo's folder in the Hugging Face cache
T = TypeVar("T")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_ERROR_TEXT_CHARS = 300  # error text kept in a RunStopped message


def download(*, revision: str | None = None, local_dir: Path | None = None,
             include: Sequence[str] = ("core",), offline: bool | None = None) -> Path:
    """Fetch the parts `include` ("core", "baselines", "linking" or "all") at `revision` (None: the tested one) into
    the Hugging Face cache or `local_dir`, check their files against MANIFEST.json, and return the folder.

    Downloads into one `local_dir` take turns; one that holds another revision, or a MANIFEST.json of its own, is
    refused. `offline` (None: $HF_HUB_OFFLINE): only check the files on disk.
    """
    parts, patterns = _parts(include)
    local = Path(local_dir).resolve() if local_dir is not None else None
    if is_offline(offline):
        if local is not None and not (local / "MANIFEST.json").is_file():
            raise InputError(f"{local} holds no benchmark files and the network is off: run `textprefbench download` "
                             "with network")
        root = (locate(local, revision=revision, offline=True) if local is not None else
                _cached(revision or TESTED_REVISION, parts, patterns))
        for rel, entry in _files(root, patterns).items():
            check_file(root, rel, entry, revision=resolved_revision(root))
        return root
    if local is None:
        return _download(revision or TESTED_REVISION, None, patterns)
    local.mkdir(parents=True, exist_ok=True)
    with datasets.manifest_lock(local, waiting=f"Waiting for another download into {local}"):
        commit = _commit(revision or TESTED_REVISION)
        parts = sorted({*parts, *_check_local_dir(local, commit)})
        root = _download(commit, local, patterns)
        _write_source(root, commit, parts)
        return root


def _download(revision: str, local: Path | None, patterns: list[str]) -> Path:
    from huggingface_hub import constants, hf_hub_download, snapshot_download

    where = {"repo_type": "dataset", "revision": revision, "local_dir": local}
    # A local_dir's MANIFEST.json is always fetched: the Hub client returns the file on disk if it cannot reach the Hub
    manifest_path = Path(_hub_call(lambda: hf_hub_download(REPO_ID, "MANIFEST.json", force_download=local is not None,
                                                           **where), revision))
    files = _files(manifest_path.parent, patterns)
    if missing := [entry["bytes"] for rel, entry in files.items() if not (manifest_path.parent / rel).is_file()]:
        size = f"{sum(missing) / 1e6:.0f} MB" if sum(missing) >= 1e6 else f"{sum(missing) / 1e3:.0f} kB"
        say(f"Downloading TextPrefBench {revision[:7]} ({size}) to {local or constants.HF_HUB_CACHE}")
    root = Path(_hub_call(lambda: snapshot_download(REPO_ID, allow_patterns=patterns, **where), revision))
    commit = revision if local is not None else root.name
    _warn_untested(commit)
    for rel, entry in files.items():
        try:
            check_file(root, rel, entry, revision=commit)
        except IntegrityError:  # fetched again: the Hub client keeps a file on disk without hashing it
            _hub_call(lambda: hf_hub_download(REPO_ID, rel, force_download=True, **where), revision)
            check_file(root, rel, entry, revision=commit)
    return root


def _check_local_dir(local: Path, commit: str) -> list[str]:
    """The parts already downloaded into `local`; InputError if it holds another revision than `commit`, or a dataset
    directory, whose tables and MANIFEST.json a download would replace."""
    if not (local / "MANIFEST.json").exists():
        return []
    commits = folder_commits(local)
    if commits and commit not in commits:
        raise InputError(f"{local} holds revision {commits[-1][:7]}, not {commit[:7]}: use another --local-dir")
    interrupted = (local / ".cache" / "huggingface").exists() and not (local / SOURCE).exists()  # of any revision
    if not commits and not interrupted:
        raise InputError(f"{local} holds a dataset directory or a changed download, whose files this download would "
                         "replace: use another --local-dir")
    return (_read_source(local) or {}).get("parts", [])


def _write_source(local: Path, commit: str, parts: list[str]) -> None:
    from textprefbench._version import __version__

    fileio.write_json_atomic(local / SOURCE, {
        "repo": REPO_ID, "revision": commit, "parts": parts,
        "manifest_sha256": fileio.sha256_file(local / "MANIFEST.json"), "version": __version__})


def locate(data: Path | str | None = None, *, revision: str | None = None, offline: bool | None = None) -> Path:
    """The benchmark folder: `data` (a download or dataset directory) > $TEXTPREFBENCH_DATA > the Hugging Face cache
    at `revision` (None: the tested one; a commit, or any revision offline) > a download. A `revision` given with a
    folder must be the folder's. `offline` None means $HF_HUB_OFFLINE; offline and not on disk is an InputError.
    """
    offline = is_offline(offline)
    if data is not None or os.environ.get("TEXTPREFBENCH_DATA"):
        where = "--data" if data is not None else "TEXTPREFBENCH_DATA"
        root = Path(data if data is not None else os.environ["TEXTPREFBENCH_DATA"])
        if not (root / "MANIFEST.json").is_file():
            raise InputError(f"{where} {root} holds no MANIFEST.json: pass a benchmark download (`textprefbench "
                             "download --local-dir DIR`) or a dataset directory")
        root = root.resolve()
        if revision is not None:
            _check_folder_revision(root, revision, where, offline)
        return root
    revision = revision or TESTED_REVISION
    if offline or _COMMIT.fullmatch(revision):
        try:
            root = _cached(revision, *_parts(["core"]))
            _warn_untested(root.name)
            return root
        except InputError:
            if offline:
                raise
    return download(revision=revision, offline=False)


def _check_folder_revision(root: Path, revision: str, where: str, offline: bool) -> None:
    """InputError unless the folder `root` holds `revision`."""
    commits = folder_commits(root)
    if not commits:
        raise InputError(f"--revision {revision} does not apply to {where} {root}, which records no revision: leave "
                         f"out one of them")
    if not _COMMIT.fullmatch(revision) and offline:
        raise InputError(f"offline, --revision {revision} cannot be checked against {where} {root}: pass its commit, "
                         "or leave out one of them")
    if _commit(revision) not in commits:
        raise InputError(f"{where} {root} holds revision {commits[-1][:7]}, not {revision}: leave out --revision, or "
                         f"pass a download of {revision}")


def folder_commits(root: Path) -> list[str]:
    """The commits the folder `root` holds: its snapshot name or SOURCE, else, for a plain copy, those that served its
    MANIFEST.json (resources/known_manifests.json, oldest first); [] for a dataset directory."""
    from textprefbench import identity

    if (held := resolved_revision(root)) is not None:
        return [held]
    known = identity.known_manifest(fileio.sha256_file(Path(root) / "MANIFEST.json"))
    return known["revisions"] if known else []


def resolved_revision(root: Path) -> str | None:
    """Commit of a download: its Hugging Face snapshot folder name or SOURCE, else None."""
    root = Path(root)
    if _snapshot(root):
        return root.name
    source = _read_source(root)
    return source["revision"] if source is not None else None


def _snapshot(root: Path) -> bool:
    """Whether `root` is a snapshot of the benchmark in a Hugging Face cache (a local_dir named so is not)."""
    return root.parent.name == "snapshots" and root.parent.parent.name == CACHE_FOLDER and bool(
        _COMMIT.fullmatch(root.name))


def is_offline(offline: bool | None = None) -> bool:
    """`offline`, or if None, whether $HF_HUB_OFFLINE is set (1, true, yes or on)."""
    if offline is not None:
        return bool(offline)
    return os.environ.get("HF_HUB_OFFLINE", "").strip().upper() in {"1", "ON", "YES", "TRUE"}


def check_file(root: Path, rel: str, entry: Mapping, *, revision: str | None = None) -> Path:
    """`root/rel`, its size and SHA-256 checked against its MANIFEST.json `entry` (hashed once while the file stays
    the same): IntegrityError if it differs, InputError if it is missing. `revision`: the commit of a download."""
    path = Path(root) / rel
    include = part_of(rel) or "all"
    if not path.is_file():
        raise InputError(f"{rel} is missing from {root}: download the part that holds it "
                         f"(`textprefbench download --include {include}`)")
    if path.stat().st_size != entry["bytes"] or fileio.digest_once(path, fileio.sha256_file) != entry["sha256"]:
        where = "" if _snapshot(Path(root)) else f" --local-dir {root}"
        fix = (f"download again with `textprefbench download --revision {revision}{where} --include {include}`"
               if revision else f"copy it again from where {root} came from, or pass a benchmark download")
        raise IntegrityError(f"{rel} differs from MANIFEST.json: {fix}")
    return path


def fetch(root: Path, rel: str, revision: str) -> Path | None:
    """Fetch one file of a `download` (cache or `local_dir`) at `revision`, unchecked; None for a copy or a dataset
    directory."""
    from huggingface_hub import hf_hub_download

    root = Path(root)
    if resolved_revision(root) is None:
        return None
    snapshot = _snapshot(root)
    say(f"Downloading {rel} of TextPrefBench {revision[:7]}")
    return Path(_hub_call(lambda: hf_hub_download(REPO_ID, rel, repo_type="dataset", revision=revision,
                                                  cache_dir=root.parents[2] if snapshot else None,
                                                  local_dir=None if snapshot else root), revision))


def part_of(rel: str) -> str | None:
    """The part whose patterns select `rel` (the first one), else None."""
    return next((part for part, patterns in PARTS.items() if _selected(rel, patterns)), None)


def _parts(include: Sequence[str]) -> tuple[list[str], list[str]]:
    """(the parts `include` names, their file patterns)."""
    if isinstance(include, str):
        include = [include]
    if unknown := sorted(set(include) - set(PARTS) - {"all"}):
        raise InputError(f"unknown part {', '.join(unknown)}: use {', '.join(PARTS)} or all")
    parts = list(PARTS) if "all" in include else [part for part in PARTS if part in include]
    return parts, [pattern for part in parts for pattern in PARTS[part]]


def _selected(rel: str, patterns: Sequence[str]) -> bool:
    """fnmatch, as the Hub's allow_patterns: `*` also matches "/"."""
    return any(fnmatch.fnmatchcase(rel, pattern) for pattern in patterns)


def _commit(revision: str) -> str:
    """The commit of `revision`: itself if a commit, else asked from the Hub."""
    if _COMMIT.fullmatch(revision):
        return revision
    from huggingface_hub import HfApi

    return _hub_call(lambda: HfApi().dataset_info(REPO_ID, revision=revision).sha, revision)


def _cached(revision: str, parts: Sequence[str], patterns: Sequence[str]) -> Path:
    """The Hugging Face cache snapshot of `revision`; InputError unless it holds every file of `patterns`."""
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(REPO_ID, "MANIFEST.json", revision=revision, repo_type="dataset")
    if isinstance(found, str):
        root = Path(found).parent
        if all((root / rel).is_file() for rel in _files(root, patterns)):
            return root
    again = "" if revision == TESTED_REVISION else f" --revision {revision}"
    raise InputError(f"the benchmark ({', '.join(parts)} at {revision[:7]}) is not in the Hugging Face cache and the "
                     f"network is off: run `textprefbench download{again}` with network, or pass --data with a "
                     "download")


def _files(root: Path, patterns: Sequence[str]) -> dict[str, dict]:
    """The entries of `root/MANIFEST.json` for the files that `patterns` select."""
    path = root / "MANIFEST.json"
    files = datasets.parse_manifest(path.read_bytes(), path)["files"]
    return {rel: entry for rel, entry in sorted(files.items()) if _selected(rel, patterns)}


def _read_source(root: Path) -> dict | None:
    """The download record (SOURCE) of `root`; None if there is none for its MANIFEST.json as it is now."""
    source = fileio.read_json(Path(root) / SOURCE)
    if (isinstance(source, dict) and (Path(root) / "MANIFEST.json").is_file()
            and source.get("manifest_sha256") == fileio.sha256_file(Path(root) / "MANIFEST.json")):
        return source
    return None


def _warn_untested(revision: str) -> None:
    from textprefbench._version import __version__

    if revision != TESTED_REVISION:
        warn(f"revision {revision[:7]} is untested with textprefbench {__version__} (tested: {TESTED_REVISION[:7]}); "
             "it works if its MANIFEST.json lists the files and columns this version reads")


def _hub_call(call: Callable[[], T], revision: str) -> T:
    """`call()` into huggingface_hub at `revision`: InputError for a revision, file or repository the Hub does not
    show and for a folder that cannot be written, RunStopped for a full disk and for a failed transfer (a rerun
    resumes): OSError, the RuntimeError of hf_xet, the ValueError of a forced download, the errors of httpx."""
    from huggingface_hub.utils import (
        EntryNotFoundError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        return call()
    except RevisionNotFoundError:
        raise InputError(f"{REPO_ID} has no revision {revision!r}: use a branch, tag or commit of it") from None
    except RepositoryNotFoundError:  # also a gated repository, and HTTP 401 on repository URLs
        raise InputError(f"{REPO_ID} was not found or is not accessible: check HF_TOKEN (unset an invalid token; the "
                         "benchmark needs none)") from None
    except Exception as error:
        if isinstance(error, EntryNotFoundError) and not isinstance(error, LocalEntryNotFoundError):
            raise InputError(f"{REPO_ID} at {revision[:7]} lacks a file this textprefbench reads: use the tested "
                             f"revision {TESTED_REVISION[:7]}, or upgrade the package") from None
        if isinstance(error, OSError) and error.errno in NO_SPACE | NOT_WRITABLE:
            raise unwritable(error, "cannot store the benchmark files", "fix the permissions, or download to another "
                             "folder (--local-dir, or HF_HUB_CACHE)") from None
        if (not isinstance(error, (OSError, RuntimeError, ValueError))
                and type(error).__module__.split(".")[0] not in ("httpx", "httpx2")):
            raise
        text = " ".join(str(error).split())[:_ERROR_TEXT_CHARS]
        raise RunStopped(f"download from the Hugging Face Hub failed ({type(error).__name__}: {text}): check the "
                         "network and rerun; files already fetched are kept") from error
